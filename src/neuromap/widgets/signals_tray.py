"""SignalsTray widget: multi-channel waveforms (+ raw A/B ghost) & PSD spectrum + filter preview."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..dsp import DspFilterConfig, PsdResult, compute_filter_transfer_gain
from ..engine import EEGRecording
from ..theme import get_palette


class _WaveformsCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rec: EEGRecording | None = None
        self._current_sample = 0
        self._selected: list[str] = []
        self._gain_uv = 65.0
        self._window_sec = 5.0
        self._show_raw = False
        self._is_dark = True

    def update_state(
        self,
        rec: EEGRecording,
        current_sample: int,
        selected: list[str],
        gain_uv: float,
        window_sec: float,
        show_raw: bool,
        is_dark: bool,
    ) -> None:
        self._rec = rec
        self._current_sample = current_sample
        self._selected = selected
        self._gain_uv = gain_uv
        self._window_sec = window_sec
        self._show_raw = show_raw
        self._is_dark = is_dark
        self.update()

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(p.surface))

        rec = self._rec
        if rec is None:
            return

        left_m, right_m, top_m, bot_m = 52, 14, 8, 22
        plot_w = max(80, w - left_m - right_m)
        plot_h = max(50, h - top_m - bot_m)

        # Grid lines
        n_ticks = max(2, min(10, int(round(self._window_sec))))
        grid_col = QColor(255, 255, 255, 16) if self._is_dark else QColor(0, 0, 0, 16)
        painter.setFont(QFont("Cascadia Mono", 7))
        for i in range(n_ticks + 1):
            gx = left_m + (i / n_ticks) * plot_w
            painter.setPen(QPen(grid_col, 1))
            painter.drawLine(int(gx), top_m, int(gx), top_m + plot_h)
            rel_s = -self._window_sec + (i / n_ticks) * self._window_sec
            painter.setPen(QColor(p.text_muted))
            lbl = "0s" if abs(rel_s) < 0.05 else f"{rel_s:.0f}s"
            painter.drawText(int(gx - 16), h - 18, 32, 14, Qt.AlignCenter, lbl)

        active = self._selected[:12]
        if not active:
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                left_m, top_m, plot_w, plot_h, Qt.AlignCenter,
                "Click any electrode on the 2D or 3D brain map to inspect its waveform",
            )
            return

        win_samples = max(16, int(round(self._window_sec * rec.sfreq)))
        end_s = min(rec.n_samples - 1, max(0, self._current_sample))
        start_s = max(0, end_s - win_samples + 1)
        actual_len = max(2, end_s - start_s + 1)
        step = max(1, actual_len // max(120, plot_w))
        row_h = plot_h / len(active)
        uv_to_px = (row_h * 0.42) / max(10.0, self._gain_uv)
        name_map = {ch: idx for idx, ch in enumerate(rec.channel_names)}

        label_font = QFont("Cascadia Mono", 7)
        label_font.setBold(True)
        painter.setFont(label_font)

        for r_idx, ch_name in enumerate(active):
            ch_idx = name_map.get(ch_name)
            if ch_idx is None:
                continue
            mid_y = top_m + (r_idx + 0.5) * row_h
            col = QColor(rec.channel_colors.get(ch_name, p.accent))

            # Baseline rule
            painter.setPen(QPen(QColor(255, 255, 255, 10) if self._is_dark else QColor(0, 0, 0, 10), 1))
            painter.drawLine(left_m, int(mid_y), left_m + plot_w, int(mid_y))

            # Label
            painter.setPen(col)
            painter.drawText(4, int(mid_y - 8), left_m - 12, 16, Qt.AlignRight | Qt.AlignVCenter, ch_name)

            # Optional raw ghost trace
            if self._show_raw:
                ghost = QPainterPath()
                raw_arr = rec.raw_channels[ch_idx]
                first = True
                for s in range(start_s, end_s + 1, step):
                    x = left_m + ((s - start_s) / max(1, win_samples - 1)) * plot_w
                    y = mid_y - max(-row_h * 0.48, min(row_h * 0.48, float(raw_arr[s]) * uv_to_px))
                    if first:
                        ghost.moveTo(x, y)
                        first = False
                    else:
                        ghost.lineTo(x, y)
                gcol = QColor(154, 160, 166, 72) if self._is_dark else QColor(95, 99, 104, 68)
                painter.setPen(QPen(gcol, 1.0))
                painter.drawPath(ghost)

            # Active trace
            path = QPainterPath()
            sig_arr = rec.active_channels[ch_idx]
            first = True
            for s in range(start_s, end_s + 1, step):
                x = left_m + ((s - start_s) / max(1, win_samples - 1)) * plot_w
                y = mid_y - max(-row_h * 0.48, min(row_h * 0.48, float(sig_arr[s]) * uv_to_px))
                if first:
                    path.moveTo(x, y)
                    first = False
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(col, 1.4))
            painter.drawPath(path)


class _PsdCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._psd: PsdResult | None = None
        self._sfreq = 160.0
        self._preview_cfg: DspFilterConfig | None = None
        self._preview_title = ""
        self._is_dark = True

    def update_state(
        self,
        psd: PsdResult,
        sfreq: float,
        preview_cfg: DspFilterConfig | None,
        preview_title: str,
        is_dark: bool,
    ) -> None:
        self._psd = psd
        self._sfreq = sfreq
        self._preview_cfg = preview_cfg
        self._preview_title = preview_title
        self._is_dark = is_dark
        self.update()

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(p.surface))

        psd = self._psd
        if psd is None or psd.freqs.size < 2:
            return

        left_m, right_m, top_m, bot_m = 46, 16, 14, 24
        plot_w = max(80, w - left_m - right_m)
        plot_h = max(50, h - top_m - bot_m)
        max_f = min(65.0, self._sfreq * 0.5)
        mask = psd.freqs <= max_f
        freqs = psd.freqs[mask]
        db = psd.power_db[mask]
        if freqs.size < 2:
            return

        y_min = max(-45.0, float(np.min(db)) - 3.0)
        y_max = max(y_min + 20.0, float(np.max(db)) + 6.0)

        # Canonical EEG band shading
        bands = [
            (0.5, 4.0, "δ", QColor(99, 102, 241, 20)),
            (4.0, 8.0, "θ", QColor(139, 92, 246, 20)),
            (8.0, 12.5, "μ/α", QColor(16, 185, 129, 26)),
            (12.5, 30.0, "β", QColor(59, 130, 246, 22)),
            (30.0, 50.0, "γ", QColor(245, 158, 11, 20)),
        ]
        painter.setFont(QFont("Cascadia Mono", 7))
        for f0, f1, label, col in bands:
            if f0 >= max_f:
                continue
            x0 = left_m + (f0 / max_f) * plot_w
            x1 = left_m + (min(f1, max_f) / max_f) * plot_w
            painter.fillRect(int(x0), top_m, int(max(1, x1 - x0)), plot_h, col)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(int(x0), top_m + 2, int(max(14, x1 - x0)), 14, Qt.AlignCenter, label)

        # Axes ticks
        painter.setPen(QColor(p.text_muted))
        for f_tick in range(0, int(max_f) + 1, 10):
            gx = left_m + (f_tick / max_f) * plot_w
            painter.drawText(int(gx - 12), h - 18, 24, 14, Qt.AlignCenter, f"{f_tick}")
        painter.drawText(4, top_m, left_m - 8, 14, Qt.AlignRight, f"{y_max:.0f}dB")
        painter.drawText(4, top_m + plot_h - 14, left_m - 8, 14, Qt.AlignRight, f"{y_min:.0f}dB")

        def to_pt(freq_val: float, db_val: float) -> tuple[float, float]:
            x = left_m + (freq_val / max_f) * plot_w
            y = top_m + (1.0 - (db_val - y_min) / max(1e-6, y_max - y_min)) * plot_h
            return x, max(top_m, min(top_m + plot_h, y))

        # Active PSD curve
        path = QPainterPath()
        for i in range(freqs.size):
            x, y = to_pt(float(freqs[i]), float(db[i]))
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(QColor(p.accent), 1.8))
        painter.drawPath(path)

        # Optional predicted filter preview overlay
        if self._preview_cfg is not None:
            gain = compute_filter_transfer_gain(freqs, self._sfreq, self._preview_cfg)
            pred_db = db + 10.0 * np.log10(np.maximum(1e-5, gain))
            p_path = QPainterPath()
            for i in range(freqs.size):
                x, y = to_pt(float(freqs[i]), float(pred_db[i]))
                if i == 0:
                    p_path.moveTo(x, y)
                else:
                    p_path.lineTo(x, y)
            pen = QPen(QColor(p.good), 2.0, Qt.DashLine)
            painter.setPen(pen)
            painter.drawPath(p_path)


class SignalsTray(QFrame):
    clear_preview_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(180)
        self.setMaximumHeight(240)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        hdr = QWidget()
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(12, 7, 12, 7)
        h_lay.setSpacing(10)

        seg = QFrame()
        seg.setObjectName("SegContainer")
        s_lay = QHBoxLayout(seg)
        s_lay.setContentsMargins(2, 2, 2, 2)
        s_lay.setSpacing(2)
        self._btn_wave = QPushButton("Waveforms")
        self._btn_wave.setObjectName("SegBtn")
        self._btn_wave.setCheckable(True)
        self._btn_wave.setChecked(True)
        self._btn_psd = QPushButton("PSD Spectrum")
        self._btn_psd.setObjectName("SegBtn")
        self._btn_psd.setCheckable(True)
        grp = QButtonGroup(self)
        grp.addButton(self._btn_wave)
        grp.addButton(self._btn_psd)
        self._btn_wave.clicked.connect(lambda: self._stack.setCurrentIndex(0))
        self._btn_psd.clicked.connect(lambda: self._stack.setCurrentIndex(1))
        s_lay.addWidget(self._btn_wave)
        s_lay.addWidget(self._btn_psd)
        h_lay.addWidget(seg)

        self._preview_lbl = QLabel("")
        self._preview_lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
        self._preview_lbl.setVisible(False)
        h_lay.addWidget(self._preview_lbl)

        self._clear_prev_btn = QPushButton("✕")
        self._clear_prev_btn.setObjectName("GhostBtn")
        self._clear_prev_btn.setFixedSize(22, 22)
        self._clear_prev_btn.setVisible(False)
        self._clear_prev_btn.clicked.connect(self.clear_preview_requested.emit)
        h_lay.addWidget(self._clear_prev_btn)

        h_lay.addStretch(1)
        self._peak_lbl = QLabel("Peak: 10.2 Hz")
        self._peak_lbl.setObjectName("MonoMuted")
        h_lay.addWidget(self._peak_lbl)
        lay.addWidget(hdr)

        div = QFrame()
        div.setObjectName("Divider")
        lay.addWidget(div)

        self._stack = QStackedWidget()
        self._wave_canvas = _WaveformsCanvas()
        self._psd_canvas = _PsdCanvas()
        self._stack.addWidget(self._wave_canvas)
        self._stack.addWidget(self._psd_canvas)
        lay.addWidget(self._stack, 1)

    def show_psd_tab(self) -> None:
        self._btn_psd.setChecked(True)
        self._stack.setCurrentIndex(1)

    def update_state(
        self,
        recording: EEGRecording,
        current_sample: int,
        selected_channels: list[str],
        gain_uv: float,
        window_sec: float,
        show_raw: bool,
        psd: PsdResult,
        preview_cfg: DspFilterConfig | None,
        preview_title: str,
        is_dark: bool,
    ) -> None:
        p = get_palette(is_dark)
        self._peak_lbl.setText(f"Peak: {psd.peak_freq_hz:.1f} Hz")
        has_prev = preview_cfg is not None
        self._preview_lbl.setVisible(has_prev)
        self._clear_prev_btn.setVisible(has_prev)
        if has_prev:
            self._preview_lbl.setText(f"Previewing: {preview_title}")
            self._preview_lbl.setStyleSheet(f"color: {p.good}; font-size: 11px; font-weight: 600;")

        self._wave_canvas.update_state(recording, current_sample, selected_channels, gain_uv, window_sec, show_raw, is_dark)
        self._psd_canvas.update_state(psd, recording.sfreq, preview_cfg, preview_title, is_dark)
