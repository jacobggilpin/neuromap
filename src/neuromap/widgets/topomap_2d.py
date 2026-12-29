"""High-DPI QPainter 2D Scalp Topomap with 128x128 IDW interpolation, SQI rings, and click-to-toggle."""

from __future__ import annotations

import math
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QWidget

from ..config import MONTAGE_2D_COORDS, UNIFIED_LUT_256
from ..engine import EEGRecording
from ..theme import get_palette


class Topomap2DWidget(QWidget):
    channel_toggled = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._recording: EEGRecording | None = None
        self._voltages_uv: np.ndarray | None = None
        self._selected: set[str] = set()
        self._vmax_uv: float = 55.0
        self._sqi_status: dict[str, str] = {}
        self._is_dark = True
        self._hovered_ch: str | None = None
        self._cx = 0.0
        self._cy = 0.0
        self._radius = 100.0
        self._last_img: QImage | None = None

    def update_state(
        self,
        recording: EEGRecording,
        voltages_uv: np.ndarray,
        selected_channels: list[str],
        vmax_uv: float,
        sqi_status_map: dict[str, str],
        is_dark: bool,
    ) -> None:
        self._recording = recording
        self._voltages_uv = voltages_uv
        self._selected = set(selected_channels)
        self._vmax_uv = max(5.0, float(vmax_uv))
        self._sqi_status = sqi_status_map
        self._is_dark = is_dark
        self.update()

    def _hit_test(self, x: float, y: float) -> str | None:
        if self._recording is None:
            return None
        best_ch: str | None = None
        best_d2 = 16.0 * 16.0
        for ch in self._recording.interp_2d.valid_channel_names:
            cx_n, cy_n = MONTAGE_2D_COORDS[ch]
            px = self._cx + cx_n * self._radius
            py = self._cy - cy_n * self._radius
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_ch = ch
        return best_ch

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        ch = self._hit_test(event.x(), event.y())
        if ch != self._hovered_ch:
            self._hovered_ch = ch
            self.setCursor(Qt.PointingHandCursor if ch else Qt.ArrowCursor)
            self.update()

    def leaveEvent(self, _event) -> None:
        self._hovered_ch = None
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            ch = self._hit_test(event.x(), event.y())
            if ch:
                self.channel_toggled.emit(ch)

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(p.bg))

        rec = self._recording
        volts = self._voltages_uv
        if rec is None or volts is None:
            return

        self._radius = max(55.0, min(w - 92, h - 54) * 0.44)
        self._cx = w * 0.47
        self._cy = h * 0.52
        r = self._radius

        # 1. Head outline, ears, nose
        head_pen = QPen(QColor(p.border), 2.0)
        painter.setPen(head_pen)
        painter.setBrush(QColor(p.surface))
        # Ears
        painter.drawEllipse(int(self._cx - r * 1.07), int(self._cy - r * 0.16), int(r * 0.16), int(r * 0.32))
        painter.drawEllipse(int(self._cx + r * 0.91), int(self._cy - r * 0.16), int(r * 0.16), int(r * 0.32))
        # Nose
        nose = QPainterPath()
        nose.moveTo(self._cx - r * 0.14, self._cy - r * 0.98)
        nose.lineTo(self._cx, self._cy - r * 1.13)
        nose.lineTo(self._cx + r * 0.14, self._cy - r * 0.98)
        painter.drawPath(nose)
        # Main scalp disk
        painter.drawEllipse(int(self._cx - r), int(self._cy - r), int(2 * r), int(2 * r))

        # 2. Vectorized 128x128 IDW heatmap
        cache = rec.interp_2d
        if cache.valid_channel_indices:
            valid_v = volts[cache.valid_channel_indices].astype(np.float32)
            grid = cache.idw_matrix @ valid_v
            norm = np.clip((grid / self._vmax_uv) * 0.5 + 0.5, 0.0, 1.0)
            lut_idx = np.round(norm * 255.0).astype(np.uint8)
            rgba = UNIFIED_LUT_256[lut_idx].copy()
            rgba[:, 3] = np.clip(rgba[:, 3].astype(np.float32) * cache.alpha_mask, 0, 255).astype(np.uint8)
            img = QImage(rgba.data, cache.grid_res, cache.grid_res, cache.grid_res * 4, QImage.Format_RGBA8888)
            draw_size = r * 2.1
            painter.drawImage(
                int(self._cx - draw_size * 0.5),
                int(self._cy - draw_size * 0.5),
                img.scaled(int(draw_size), int(draw_size), Qt.IgnoreAspectRatio, Qt.SmoothTransformation),
            )

        # Crisp scalp ring overlay
        painter.setPen(QPen(QColor(p.border), 1.6))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(int(self._cx - r), int(self._cy - r), int(2 * r), int(2 * r))

        # 3. Electrodes, selection rings, and SQI status rings
        font = QFont("Cascadia Mono", 7)
        font.setBold(True)
        painter.setFont(font)

        for idx, ch in zip(cache.valid_channel_indices, cache.valid_channel_names):
            cx_n, cy_n = MONTAGE_2D_COORDS[ch]
            px = self._cx + cx_n * r
            py = self._cy - cy_n * r
            is_sel = ch in self._selected
            is_hov = ch == self._hovered_ch
            sqi_st = self._sqi_status.get(ch, "GOOD")

            if sqi_st == "BAD":
                painter.setPen(QPen(QColor(p.bad), 2.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(int(px - 8), int(py - 8), 16, 16)
            elif sqi_st == "WARN":
                painter.setPen(QPen(QColor(p.warn), 1.6))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(int(px - 7), int(py - 7), 14, 14)

            if is_sel:
                ch_col = QColor(rec.channel_colors.get(ch, p.accent))
                painter.setPen(QPen(QColor("#FFFFFF") if self._is_dark else QColor("#131314"), 1.6))
                painter.setBrush(ch_col)
                painter.drawEllipse(int(px - 5), int(py - 5), 10, 10)
            elif is_hov:
                painter.setPen(QPen(QColor(p.accent), 1.8))
                painter.setBrush(QColor(p.surface))
                painter.drawEllipse(int(px - 5), int(py - 5), 10, 10)
            else:
                dot_col = QColor(240, 240, 240, 185) if self._is_dark else QColor(25, 25, 30, 160)
                painter.setPen(Qt.NoPen)
                painter.setBrush(dot_col)
                painter.drawEllipse(int(px - 2.3), int(py - 2.3), 5, 5)

            if is_sel or is_hov or ch in ("Fp1", "Fp2", "Cz", "C3", "C4", "O1", "O2"):
                painter.setPen(QColor("#FFFFFF") if self._is_dark else QColor("#1F1F1F"))
                painter.drawText(int(px - 18), int(py - 17), 36, 11, Qt.AlignCenter, ch)

        # 4. Vertical Coolwarm colorbar on right edge
        bar_w = 10
        bar_h = int(min(180, r * 1.45))
        bar_x = w - 44
        bar_y = int(self._cy - bar_h * 0.5)
        for dy in range(bar_h):
            t = 1.0 - dy / max(1, bar_h - 1)
            rgb = UNIFIED_LUT_256[int(round(t * 255))]
            painter.setPen(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2])))
            painter.drawLine(bar_x, bar_y + dy, bar_x + bar_w, bar_y + dy)
        painter.setPen(QPen(QColor(p.border), 1))
        painter.drawRect(bar_x, bar_y, bar_w, bar_h)

        painter.setPen(QColor(p.text_muted))
        painter.drawText(bar_x - 10, bar_y - 14, 48, 12, Qt.AlignLeft, f"+{int(self._vmax_uv)}µV")
        painter.drawText(bar_x - 10, bar_y + bar_h // 2 - 6, 36, 12, Qt.AlignLeft, "")
        painter.drawText(bar_x - 10, bar_y + bar_h + 3, 48, 12, Qt.AlignLeft, f"-{int(self._vmax_uv)}µV")

        # 5. Hover readout pill
        if self._hovered_ch and self._hovered_ch in rec.channel_names:
            c_idx = rec.channel_names.index(self._hovered_ch)
            val = float(volts[c_idx]) if c_idx < volts.size else 0.0
            sqi_st = self._sqi_status.get(self._hovered_ch, "GOOD")
            lbl = f"{self._hovered_ch}: {val:+.1f} µV · {sqi_st}"
            painter.setPen(QPen(QColor(p.border), 1))
            painter.setBrush(QColor(p.surface))
            painter.drawRoundedRect(12, 10, 178, 22, 6, 6)
            painter.setPen(QColor(p.text))
            painter.drawText(20, 10, 162, 22, Qt.AlignVCenter | Qt.AlignLeft, lbl)
